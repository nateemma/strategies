"""041 follow-up arms (research/nnmt2/mt2tx/preregistration.json): MT2T's / MT2B's entries with exits at the
triple-barrier label's own barriers (NNMT/_barrier_exits.py).

  build   plan_mt2tx (from plan_mt2tr: same per-fold thresholds and params snapshot) and plan_mt2bx (from plan_mt2b);
          model_source: never trains; model keys asserted == the bases'
  check   per fold, both arms: thresholds loaded, entry rule vs the committed signal tables, exit reasons, and a
          replay of every barrier exit from the OHLC cache (reason and close_date)          -> mt2tx/check.json
  judge   judge_one(mt2tx, mt2b) = the rule; descriptive mt2tx vs mt2tr, mt2bx vs mt2b, mt2tx vs mt2bx
                                                                                             -> mt2tx/verdicts.json

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.mt2tx build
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
HERE = Path(__file__).resolve().parent / "mt2tx"
FOLDS = STRAT / "evaluation" / "folds"
SIG = STRAT / "research" / "nnnc_framework" / "signals"
USER = STRAT.parent

ARMS = {
    "mt2tx": {"cls": "NNMT2_LR_RI_TBE_BX", "base": "NNMT2_LR_RI_TBE", "src": "mt2tr", "table": "MT2T"},
    "mt2bx": {"cls": "NNMT2_LR_RI_TBA_BT_BX", "base": "NNMT2_LR_RI_TBA_BT", "src": "mt2b", "table": "MT2B"},
}
OTHER_EXITS = {"stop_loss", "trailing_stop_loss", "force_exit"}
REPLAY_MIN_AGREE = 0.99


def _plan(tag: str) -> dict:
    return json.loads((FOLDS / f"plan_{tag}.json").read_text())


def build() -> int:
    from research.nnmt2.vx_veto import _key_of

    for arm, a in ARMS.items():
        p = copy.deepcopy(_plan(a["src"]))
        p.update(run_id=f"041_{arm}", base_strategy=a["cls"],
                 model_source=f"plan_{a['src']}.json ({a['base']}: same windows and seed, same model keys); never trains",
                 note=f"041 follow-up: {a['src']} entries + barrier exits (research/nnmt2/mt2tx/preregistration.json)")
        for k in ("threshold_picks", "mt2tr_note"):
            p.pop(k, None)
        for f in p["folds"]:
            fc = f"{arm.upper()}_{f['fold_id']}"
            f.update(strategy_class=fc, model_dir=f"user_data/strategies/saved_data/{fc}", arm_tag=f"{arm}_{f['fold_id']}",
                     status="planned")
            for k in ("n_trades", "model_artifact_verified", "arm_returncode"):
                f.pop(k, None)
        (FOLDS / f"plan_{arm}.json").write_text(json.dumps(p, indent=2))
    keys = {n: _key_of(n) for a in ARMS.values() for n in (a["base"], a["cls"])}
    if any(keys[a["base"]] != keys[a["cls"]] for a in ARMS.values()):
        raise SystemExit(f"REFUSED: model keys differ: {keys}")
    print(json.dumps({"built": list(ARMS), "keys": keys}))
    return 0


def _ohlc(pair: str) -> pd.DataFrame:
    from Framework import TrainingSignals as TS
    from research.indicator_screen import harvest as H

    c = H.read_cache(pair, ["open", "high", "low", "close"]).reset_index(drop=True)
    c["date"] = pd.to_datetime(c["date"], utc=True)
    c["atr"] = TS._atr(c)
    return c


def replay(t: pd.DataFrame, spec: dict, cache: dict) -> pd.DataFrame:
    """Expected barrier exit per trade: (reason, close_date) from the cache's closes, as BarrierExitMixin trades it."""
    rows = []
    for r in t.itertuples():
        c = cache.setdefault(r.pair, _ohlc(r.pair))
        i = np.flatnonzero((c["date"] == r.date).to_numpy())
        if not len(i):
            rows.append((None, None))
            continue
        i = int(i[0])
        cl = c["close"].to_numpy(float)
        w = max(spec.get("floor", 1e-9), spec["atr_scale"] * c["atr"].iloc[i] / cl[i])
        fut = cl[i + 1: i + spec["horizon"] + 1]
        hit = np.flatnonzero((fut >= cl[i] * (1 + w)) | (fut <= cl[i] * (1 - w)))
        k = int(hit[0]) + 1 if len(hit) else spec["horizon"]
        reason = "barrier_time" if not len(hit) else ("barrier_up" if fut[k - 1] >= cl[i] * (1 + w) else "barrier_down")
        j = i + k + 1
        rows.append((reason, c["date"].iloc[j] if j < len(c) else None))
    return pd.DataFrame(rows, columns=["exp_reason", "exp_close"], index=t.index)


def check() -> int:
    from freqtrade.data.btanalysis import load_backtest_data
    from pick_threshold import _load_fold_context

    res, ok, cache = {}, True, {}
    for arm, a in ARMS.items():
        plan = _plan(arm)
        agree = n_barrier = 0
        for f in plan["folds"]:
            fid = f["fold_id"]
            strat, _ = _load_fold_context(f["strategy_class"], plan["family"], plan["config"])
            strat.ft_load_hyper_params(False)
            et = float(strat.prediction_threshold.value)
            want = float((plan.get("thresholds") or {}).get(fid, 0.8))
            rec = json.loads((STRAT / "regime" / "arms" / f"{f['arm_tag']}_{fid.upper()}.json").read_text())
            t = load_backtest_data(USER / "backtest_results" / rec["result_file"], rec["strategy"])
            t = t.assign(date=pd.to_datetime(t["open_date"], utc=True) - pd.Timedelta("15min"),
                         close_date=pd.to_datetime(t["close_date"], utc=True))
            s = pd.read_parquet(SIG / f"{a['table']}_{fid}.parquet")
            s["date"] = pd.to_datetime(s["date"], utc=True)
            s["entry"] = s["p_trading_trade"] if a["table"] == "MT2B" else s["p_hit_hit"] * s["p_signal_up"]
            m = t[["pair", "date"]].merge(s[["pair", "date", "entry"]], on=["pair", "date"], how="left")
            reasons = t["exit_reason"].value_counts().to_dict()
            bad_reasons = {k: v for k, v in reasons.items() if not str(k).startswith("barrier_") and k not in OTHER_EXITS}
            b = t[t["exit_reason"].astype(str).str.startswith("barrier_")]
            e = replay(b, strat.BARRIER_EXIT or strat.SIGNAL_TBATR, cache)
            same = (e["exp_reason"] == b["exit_reason"]) & (e["exp_close"] == b["close_date"])
            agree += int(same.sum())
            n_barrier += len(b)
            r = {"n_trades": len(t), "entry_threshold": et, "thresholds_loaded_ok": round(et, 4) == round(want, 4),
                 "no_score": int(m["entry"].isna().sum()), "entry_violations": int((m["entry"] < et - 1e-9).sum()),
                 "exit_reasons": reasons, "unexpected_exit_reasons": bad_reasons,
                 "replay_agree": int(same.sum()), "replay_n": len(b),
                 "replay_mismatch_examples": b.loc[~same, ["pair", "date", "exit_reason", "close_date"]].assign(
                     exp_reason=e["exp_reason"], exp_close=e["exp_close"]).head(3).astype(str).to_dict("records")}
            r["pass"] = bool(r["thresholds_loaded_ok"] and r["n_trades"] > 0 and not r["no_score"]
                             and not r["entry_violations"] and not bad_reasons)
            ok &= r["pass"]
            res[f"{arm}:{fid}"] = r
            print(arm, fid, json.dumps({k: v for k, v in r.items() if k != "replay_mismatch_examples"}, default=str),
                  flush=True)
        share = agree / max(n_barrier, 1)
        res[f"{arm}:replay"] = {"agree": agree, "n": n_barrier, "share": round(share, 5), "pass": share >= REPLAY_MIN_AGREE}
        ok &= share >= REPLAY_MIN_AGREE
        print(arm, "replay", res[f"{arm}:replay"], flush=True)
    res["pass"] = bool(ok)
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / "check.json").write_text(json.dumps(res, indent=1, default=str))
    print("instrument pass:", ok)
    return 0 if ok else 1


def judge() -> int:
    from research.nnnc_switches.judge import _rec_path, judge_one

    pr_path = HERE / "preregistration.json"
    rel = pr_path.relative_to(STRAT)
    git = lambda *a: subprocess.run(["git", "-C", str(STRAT), *a], capture_output=True, text=True).stdout.strip()
    ts = git("log", "-1", "--format=%ct", "--", str(rel))
    chk = json.loads((HERE / "check.json").read_text()) if (HERE / "check.json").is_file() else {}
    bad = (["pre-registration uncommitted"] if git("status", "--porcelain", "--", str(rel)) or not ts else []) \
        + ([] if chk.get("pass") else ["instrument did not pass (INCONCLUSIVE, no P&L read)"])
    pr = json.loads(pr_path.read_text())
    if not bad:
        bad = [f"record older than the pre-registration: {p.name}" for arm in ARMS for f in pr["folds"]
               if (p := _rec_path(arm, f)).is_file() and p.stat().st_mtime <= float(ts)]
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    bar = judge_one(pr, "mt2tx", "mt2b")
    d = bar["verdict"]
    if d == "PASS" and min(bar["early_gain_pp"], bar["late_gain_pp"]) < pr["small_margin_pp"]:
        d = "INCONCLUSIVE"
    out = {"label": pr["label"], "decision": "PASS (PROVISIONAL)" if d == "PASS" else d, "vs_mt2b": bar,
           "descriptive": {f"{a} vs {c}": judge_one(pr, a, c)
                           for a, c in (("mt2tx", "mt2tr"), ("mt2bx", "mt2b"), ("mt2tx", "mt2bx"))}}
    (HERE / "verdicts.json").write_text(json.dumps(out, indent=1, default=str))
    for k, r in [("mt2tx vs mt2b", bar), *out["descriptive"].items()]:
        print(f"{k}: {r['verdict']} arm {r['arm_pp']:.2f} ctl {r['ctl_pp']:.2f} early {r['early_gain_pp']:+.2f} "
              f"late {r['late_gain_pp']:+.2f} paired {r['paired']['verdict']} p {r['paired']['p']} "
              f"trades {r['arm_trades']}/{r['ctl_trades']}")
    print("decision:", out["decision"])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check", "judge"])
    return {"build": build, "check": check, "judge": judge}[ap.parse_args(argv).cmd]()


if __name__ == "__main__":
    raise SystemExit(main())
