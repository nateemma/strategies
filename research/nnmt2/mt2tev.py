"""041 follow-up arm (research/nnmt2/mt2tev/preregistration.json): MT2T's weights, entries ranked by expected value
under the label's barrier exits (NNMT/NNMT2_LR_RI_TBE_EV.py), barrier exits as mt2tx.

  pick FOLD [...]  on the validation tail (as pick_mt2t: research.hgb_sizer tails, volume > 0), EV of every row from
                   the two-pass MT2T table + ATR14 from the OHLC cache; threshold = (1 - rate) quantile, rate = MT2B's
                   target_rate in mt2t/picks.json; 6 dp. Saved per fold      -> mt2tev/picks.json, plan_mt2tev.json
  build            plan_mt2tev from plan_mt2tx (snapshot, never trains), thresholds from picks; key asserted
  check            thresholds loaded; every entry's EV (committed MT2T table + cache ATR) >= threshold; exit reasons;
                   barrier-exit replay (research.nnmt2.mt2tx.replay)        -> mt2tev/check.json
  judge            judge_one(mt2tev, mt2b) = the rule; descriptive vs mt2tx, mt2bx, mt2tr -> mt2tev/verdicts.json
  --arm mt2tevo    build / check / judge for mt2tev's entries + thresholds with the base's own exits (no replay;
                   exit reasons must be mt2b's own vocabulary)                -> mt2tevo/

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.mt2tev pick f00
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRAT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNMT")]
HERE = Path(__file__).resolve().parent / "mt2tev"
FOLDS = STRAT / "evaluation" / "folds"
SIG = STRAT / "research" / "nnnc_framework" / "signals"
USER = STRAT.parent
PLAN = FOLDS / "plan_mt2tev.json"
CLS = "NNMT2_LR_RI_TBE_EV"
#: mt2tevo (research/nnmt2/mt2tevo/preregistration.json): mt2tev's entries and thresholds, the base's own exits
ARMS = {"mt2tev": {"cls": CLS, "src": "plan_mt2tx.json", "barrier": True, "descriptive": ("mt2tx", "mt2bx", "mt2tr")},
        "mt2tevo": {"cls": "NNMT2_LR_RI_TBE_EVO", "src": "plan_mt2tr.json", "barrier": False,
                    "descriptive": ("mt2tev", "mt2tr", "mt2bx")}}
#: mt2b's own exit vocabulary (NNMT's custom_exit / stop / ROI / exit signal)
OWN_EXITS = {"take_profit", "trailing_stop_loss", "unclog_12h", "unclog_1d", "roi", "stop_loss", "force_exit", "metric_overbought",
             "max_hold", "exit_signal", "model_exit"}
EV_TOL = 1e-5  # ATR's EWM start differs between the cache and the backtest frame


def _ev(t: pd.DataFrame, cache: dict, spec: dict | None = None) -> np.ndarray:
    """EV per row (pair, date, p_hit_hit, p_signal_up) with ATR14 from the OHLC cache; spec = the barrier
    (SIGNAL_TBATR; default MT2T's)."""
    from NNMT2_LR_RI_TBE_EV import NNMT2_LR_RI_TBE_EV as X, ev_score
    from research.nnmt2.mt2tx import _ohlc

    spec = spec or X.SIGNAL_TBATR
    w = []
    for pair, g in t.groupby("pair", sort=False):
        c = cache.setdefault(pair, _ohlc(pair))
        m = g[["date"]].merge(c[["date", "atr", "close"]], on="date", how="left")
        w.append(pd.Series(np.minimum(np.maximum(spec["atr_scale"] * m["atr"] / m["close"], spec.get("floor", 0.0)),
                                      spec.get("cap", np.inf)).to_numpy(), index=g.index))
    w = pd.concat(w).reindex(t.index).to_numpy(float)
    return ev_score(t["p_hit_hit"].to_numpy(float), t["p_signal_up"].to_numpy(float), w, X.EV_COST)


def _save(rec: dict, plan: Path = PLAN) -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / "picks.json").write_text(json.dumps(rec, indent=1))
    if plan.is_file():
        p = json.loads(plan.read_text())
        p["thresholds"] = {f: r["threshold"] for f, r in sorted(rec.items())}
        p["threshold_picks"] = {f: {k: v for k, v in r.items() if k != "fold"} for f, r in sorted(rec.items())}
        plan.write_text(json.dumps(p, indent=2))


def pick(fid: str) -> dict:
    from research.head_sizer import signals as HSS
    from research.indicator_screen import harvest as H
    from research.nnmt2.pick_mt2t import tail_rows

    HSS._no_transition()
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    fold, ts = HSS.tails(fid, pairs)
    t = HSS.two_pass(f"MT2T_{fid}", "NNMT", fold, fold.train_start)
    diff = HSS._check(t, pd.read_parquet(HSS.SIG / f"MT2T_{fid}.parquet"), ["p_hit_hit", "p_signal_up"], "MT2T")
    tail = tail_rows(t, ts, fold).reset_index(drop=True)
    tail["date"] = pd.to_datetime(tail["date"], utc=True)
    ev = _ev(tail, {})
    ev = ev[np.isfinite(ev)]
    rate = float(json.loads((STRAT / "research" / "nnmt2" / "mt2t" / "picks.json").read_text())[fid]["target_rate"])
    thr = round(float(np.quantile(ev, 1.0 - rate)), 6)
    return {"fold": fid, "mt2t_test_max_diff": diff, "target_rate": rate, "threshold": thr,
            "achieved_rate": round(float(np.mean(ev >= thr)), 5), "tail_rows": int(len(ev)),
            "share_ev_positive": round(float(np.mean(ev > 0)), 5),
            "ev_quantiles": {q: round(float(np.quantile(ev, q)), 6) for q in (0.5, 0.9, 0.99)}}


def build(arm: str = "mt2tev") -> int:
    from research.nnmt2.vx_veto import _key_of

    a = ARMS[arm]
    p = copy.deepcopy(json.loads((FOLDS / a["src"]).read_text()))
    p.update(run_id=f"041_{arm}", base_strategy=a["cls"],
             model_source="plan_mt2t.json (NNMT2_LR_RI_TBE: same windows and seed, same model keys); never trains",
             note=f"041 follow-up: MT2T entries ranked by EV, {'barrier' if a['barrier'] else 'own'} exits "
                  f"(research/nnmt2/{arm}/preregistration.json)",
             thresholds={})
    for k in ("threshold_picks", "mt2tr_note"):
        p.pop(k, None)
    for f in p["folds"]:
        fc = f"{arm.upper()}_{f['fold_id']}"
        f.update(strategy_class=fc, model_dir=f"user_data/strategies/saved_data/{fc}", arm_tag=f"{arm}_{f['fold_id']}",
                 status="planned")
        for k in ("n_trades", "model_artifact_verified", "arm_returncode"):
            f.pop(k, None)
    plan = FOLDS / f"plan_{arm}.json"
    plan.write_text(json.dumps(p, indent=2))
    if (HERE / "picks.json").is_file():
        _save(json.loads((HERE / "picks.json").read_text()), plan)
    keys = {n: _key_of(n) for n in ("NNMT2_LR_RI_TBE", a["cls"])}
    if len(set(keys.values())) != 1:
        raise SystemExit(f"REFUSED: model keys differ: {keys}")
    print(json.dumps({"built": arm, "keys": keys, "thresholds": len(json.loads(plan.read_text())["thresholds"])}))
    return 0


def check(arm: str = "mt2tev") -> int:
    from freqtrade.data.btanalysis import load_backtest_data
    from pick_threshold import _load_fold_context
    from research.nnmt2.mt2tx import OTHER_EXITS, REPLAY_MIN_AGREE, replay

    barrier = ARMS[arm]["barrier"]
    out_dir = HERE.parent / arm
    plan = json.loads((FOLDS / f"plan_{arm}.json").read_text())
    res, ok, cache, agree, nb = {}, True, {}, 0, 0
    for f in plan["folds"]:
        fid = f["fold_id"]
        strat, _ = _load_fold_context(f["strategy_class"], plan["family"], plan["config"])
        strat.ft_load_hyper_params(False)
        et, want = float(strat.prediction_threshold.value), float(plan["thresholds"][fid])
        rec = json.loads((STRAT / "regime" / "arms" / f"{f['arm_tag']}_{fid.upper()}.json").read_text())
        t = load_backtest_data(USER / "backtest_results" / rec["result_file"], rec["strategy"])
        t = t.assign(date=pd.to_datetime(t["open_date"], utc=True) - pd.Timedelta("15min"),
                     close_date=pd.to_datetime(t["close_date"], utc=True))
        s = pd.read_parquet(SIG / f"MT2T_{fid}.parquet", columns=["pair", "date", "p_hit_hit", "p_signal_up"])
        s["date"] = pd.to_datetime(s["date"], utc=True)
        m = t[["pair", "date"]].merge(s, on=["pair", "date"], how="left")
        ev = _ev(m, cache)
        reasons = t["exit_reason"].value_counts().to_dict()
        bad = {k: v for k, v in reasons.items()
               if not ((str(k).startswith("barrier_") or k in OTHER_EXITS) if barrier else k in OWN_EXITS)}
        b = t[t["exit_reason"].astype(str).str.startswith("barrier_")]
        e = replay(b, strat.SIGNAL_TBATR, cache)
        same = (e["exp_reason"] == b["exit_reason"]) & (e["exp_close"] == b["close_date"])
        agree, nb = agree + int(same.sum()), nb + len(b)
        r = {"n_trades": len(t), "threshold": want, "runtime_threshold": et,
             "threshold_loaded_ok": round(et, 6) == round(want, 6), "no_score": int(np.isnan(ev).sum()),
             "entry_violations": int((ev < want - EV_TOL).sum()),
             "entry_ev_min": round(float(np.nanmin(ev)), 6) if len(ev) else None,
             "exit_reasons": reasons, "unexpected_exit_reasons": bad,
             "replay_agree": int(same.sum()), "replay_n": len(b)}
        r["pass"] = bool(r["threshold_loaded_ok"] and r["n_trades"] > 0 and not r["no_score"]
                         and not r["entry_violations"] and not bad)
        ok &= r["pass"]
        res[fid] = r
        print(fid, json.dumps(r, default=str), flush=True)
    share = agree / max(nb, 1) if barrier else 1.0
    res["replay"] = {"agree": agree, "n": nb, "share": round(share, 5), "pass": share >= REPLAY_MIN_AGREE}
    res["pass"] = bool(ok and share >= REPLAY_MIN_AGREE)
    (out_dir / "check.json").write_text(json.dumps(res, indent=1, default=str))
    print("replay", res["replay"], "\ninstrument pass:", res["pass"])
    return 0 if res["pass"] else 1


def judge(arm: str = "mt2tev") -> int:
    from research.nnnc_switches.judge import _rec_path, judge_one

    out_dir = HERE.parent / arm
    pr_path = out_dir / "preregistration.json"
    rel = pr_path.relative_to(STRAT)
    git = lambda *a: subprocess.run(["git", "-C", str(STRAT), *a], capture_output=True, text=True).stdout.strip()
    ts = git("log", "-1", "--format=%ct", "--", str(rel))
    chk = json.loads((out_dir / "check.json").read_text()) if (out_dir / "check.json").is_file() else {}
    bad = (["pre-registration uncommitted"] if git("status", "--porcelain", "--", str(rel)) or not ts else []) \
        + ([] if chk.get("pass") else ["instrument did not pass (INCONCLUSIVE, no P&L read)"])
    pr = json.loads(pr_path.read_text())
    if not bad:
        bad = [f"record older than the pre-registration: {p.name}" for f in pr["folds"]
               if (p := _rec_path(arm, f)).is_file() and p.stat().st_mtime <= float(ts)]
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    bar = judge_one(pr, arm, "mt2b")
    d = bar["verdict"]
    if d == "PASS" and min(bar["early_gain_pp"], bar["late_gain_pp"]) < pr["small_margin_pp"]:
        d = "INCONCLUSIVE"
    out = {"label": pr["label"], "decision": "PASS (PROVISIONAL)" if d == "PASS" else d, "vs_mt2b": bar,
           "descriptive": {c: judge_one(pr, arm, c) for c in ARMS[arm]["descriptive"]}}
    (out_dir / "verdicts.json").write_text(json.dumps(out, indent=1, default=str))
    for k, r in [("mt2b", bar), *out["descriptive"].items()]:
        print(f"{arm} vs {k}: {r['verdict']} arm {r['arm_pp']:.2f} ctl {r['ctl_pp']:.2f} early {r['early_gain_pp']:+.2f} "
              f"late {r['late_gain_pp']:+.2f} paired {r['paired']['verdict']} p {r['paired']['p']} "
              f"trades {r['arm_trades']}/{r['ctl_trades']}")
    print("decision:", out["decision"])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pick", "build", "check", "judge"])
    ap.add_argument("folds", nargs="*")
    ap.add_argument("--arm", default="mt2tev", choices=list(ARMS))
    a = ap.parse_args(argv)
    if a.cmd == "pick":
        rec = json.loads((HERE / "picks.json").read_text()) if (HERE / "picks.json").is_file() else {}
        for fid in a.folds:
            rec[fid] = pick(fid)
            print(json.dumps(rec[fid]), flush=True)
            _save(rec)
        return 0
    return {"build": build, "check": check, "judge": judge}[a.cmd](a.arm)


if __name__ == "__main__":
    raise SystemExit(main())
