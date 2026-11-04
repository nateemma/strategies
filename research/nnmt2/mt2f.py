"""041 follow-up (research/nnmt2/mt2f/preregistration.json): MT2F = MT2T retrained on a FLOORED barrier
(NNMT/NNMT2_LR_RI_TBF.py: max(2%, 4 x ATR14 / close)), scored as its own strategy in three post-model arms:

  mt2fevo  EV-ranked entries (floored barrier), the base's own exits   (= mt2tevo's design; THE RULE vs mt2b)
  mt2fr    p(hit) x p(up | hit) entries, own exits                    (= mt2tr's design; descriptive)
  mt2fev   EV-ranked entries, exits at the floored barriers           (= mt2tev's design; descriptive)

  build         plan_mt2f (trains; from plan_mt2t) and the three arm plans (never train; model keys asserted ==
                NNMT2_LR_RI_TBF's)
  pick FOLD...  validation tail as pick_mt2t / mt2tev (two-pass MT2F table, research.hgb_sizer tails, volume > 0),
                target rate = MT2B's (mt2t/picks.json, same tails); score threshold (4 dp) -> plan_mt2fr, EV
                threshold (6 dp) -> plan_mt2fevo + plan_mt2fev. Saved per fold          -> mt2f/picks.json
  check         per arm and fold: threshold loaded; every entry's score / EV (committed MT2F table + cache ATR)
                >= threshold; exit vocabulary; mt2fev's barrier exits replayed            -> mt2f/check.json
  judge         judge_one(mt2fevo, mt2b) = the rule; descriptive comparisons              -> mt2f/verdicts.json

  --study mt2w  the same three arms (mt2wevo = the rule, mt2wr, mt2wev) on MT2W = MT2T with the direction loss
                weighted by barrier size (NNMT/NNMT2_LR_RI_TBW.py; research/nnmt2/mt2w/preregistration.json)

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nnmt2.mt2f build [--study mt2w]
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
FOLDS = STRAT / "evaluation" / "folds"
SIG = STRAT / "research" / "nnnc_framework" / "signals"
USER = STRAT.parent
#: study -> retrained model (tag, class), its three post-model arms (arm -> class, entry score, exits, the picks.json
#: field that is its threshold), the rule and the descriptive comparisons
STUDIES = {
    "mt2f": {"tag": "mt2f", "base": "NNMT2_LR_RI_TBF", "floor": 0.02,
             "note": "MT2T on a floored barrier, max(2%, 4 x ATR14/close)",
             "arms": {"mt2fevo": {"cls": "NNMT2_LR_RI_TBF_EVO", "score": "ev", "barrier": False, "thr": "ev_threshold"},
                      "mt2fr": {"cls": "NNMT2_LR_RI_TBF", "score": "p", "barrier": False, "thr": "threshold"},
                      "mt2fev": {"cls": "NNMT2_LR_RI_TBF_EV", "score": "ev", "barrier": True, "thr": "ev_threshold"}},
             "primary": ("mt2fevo", "mt2b"),
             "descriptive": (("mt2fevo", "mt2tevo"), ("mt2fr", "mt2b"), ("mt2fr", "mt2tr"), ("mt2fev", "mt2b"),
                             ("mt2fev", "mt2tev"), ("mt2fevo", "mt2bx"))},
    # research/nnmt2/mt2w/preregistration.json: MT2T with the direction loss weighted by barrier size
    "mt2w": {"tag": "mt2w", "base": "NNMT2_LR_RI_TBW", "floor": None,
             "note": "MT2T with the direction (signal) loss weighted by barrier size",
             "arms": {"mt2wevo": {"cls": "NNMT2_LR_RI_TBW_EVO", "score": "ev", "barrier": False, "thr": "ev_threshold"},
                      "mt2wr": {"cls": "NNMT2_LR_RI_TBW", "score": "p", "barrier": False, "thr": "threshold"},
                      "mt2wev": {"cls": "NNMT2_LR_RI_TBW_EV", "score": "ev", "barrier": True, "thr": "ev_threshold"}},
             "primary": ("mt2wevo", "mt2b"),
             "descriptive": (("mt2wevo", "mt2tevo"), ("mt2wr", "mt2b"), ("mt2wr", "mt2tr"), ("mt2wev", "mt2b"),
                             ("mt2wev", "mt2tev"), ("mt2wevo", "mt2bx"))},
    # research/nnmt2/mt2wfix/preregistration.json: the early-gap fixes (research/nnmt2/early_gap.json) on MT2W's
    # weights, each judged against mt2wevo (same model, no fix); no training
    "mt2wfix": {"tag": "mt2w", "dir": "mt2wfix", "base": "NNMT2_LR_RI_TBW", "floor": None, "trains": False,
                "cap": 0.03, "spike": {"window": 672, "q": 0.9},
                "note": "early-gap fixes on MT2W: EV barrier cap 3% (mt2wcap), volatility-spike gate (mt2wspk)",
                "arms": {"mt2wcap": {"cls": "NNMT2_LR_RI_TBW_EVC", "score": "evcap", "barrier": False,
                                     "thr": "evcap_threshold"},
                         "mt2wspk": {"cls": "NNMT2_LR_RI_TBW_EVS", "score": "evspk", "barrier": False,
                                     "thr": "evspk_threshold"}},
                "rules": (("mt2wcap", "mt2wevo"), ("mt2wspk", "mt2wevo")),
                "descriptive": (("mt2wcap", "mt2b"), ("mt2wspk", "mt2b"), ("mt2wcap", "mt2tevo"),
                                ("mt2wspk", "mt2tevo"), ("mt2wspk", "mt2wcap"))},
}
ST = STUDIES["mt2f"]


def _use(study: str) -> None:
    global ST, HERE, BASE, ARMS, RULES, DESCRIPTIVE, TABLE
    ST = STUDIES[study]
    HERE = Path(__file__).resolve().parent / ST.get("dir", ST["tag"])
    BASE, ARMS, DESCRIPTIVE = ST["base"], ST["arms"], ST["descriptive"]
    RULES = ST.get("rules", (ST.get("primary"),))
    TABLE = ST["tag"].upper()


_use("mt2f")
SCORE_TOL = {"p": 1e-6, "ev": 1e-5, "evcap": 1e-5, "evspk": 1e-5}
SPIKE_TOL = 1e-4  # relative: the cache's ATR EWM start differs from the backtest frame's  # ev: ATR's EWM start differs between the cache and the backtest frame


def _plan(tag: str) -> dict:
    return json.loads((FOLDS / f"plan_{tag}.json").read_text())


def _write_plan(tag: str, p: dict, cls: str) -> None:
    for f in p["folds"]:
        fc = f"{tag.upper()}_{f['fold_id']}"
        f.update(strategy_class=fc, model_dir=f"user_data/strategies/saved_data/{fc}", arm_tag=f"{tag}_{f['fold_id']}",
                 status="planned")
        for k in ("n_trades", "model_artifact_verified", "arm_returncode"):
            f.pop(k, None)
    p["base_strategy"] = cls
    (FOLDS / f"plan_{tag}.json").write_text(json.dumps(p, indent=2))


def build() -> int:
    from research.nnmt2.vx_veto import _key_of

    p = copy.deepcopy(_plan("mt2t"))
    p.update(run_id=f"041_{ST['tag']}", note=f"041 follow-up: {ST['note']} "
                                             f"(research/nnmt2/{ST['tag']}/preregistration.json)")
    if ST.get("trains", True) and not (FOLDS / f"plan_{ST['tag']}.json").is_file():  # never overwrite run state
        _write_plan(ST["tag"], p, BASE)
    picks = json.loads((HERE / "picks.json").read_text()) if (HERE / "picks.json").is_file() else {}
    for arm, a in ARMS.items():
        q = copy.deepcopy(_plan("mt2tr"))  # params snapshot: thresholds reach the backtest (65236096)
        for k in ("threshold_picks", "mt2tr_note"):
            q.pop(k, None)
        q.update(run_id=f"041_{arm}", thresholds={f: r[a["thr"]] for f, r in sorted(picks.items())},
                 model_source=f"plan_{ST['tag']}.json ({BASE}: same windows and seed, same model keys); never trains",
                 note=f"041 follow-up arm {arm} (research/nnmt2/{HERE.name}/preregistration.json)")
        _write_plan(arm, q, a["cls"])
    keys = {n: _key_of(n) for n in {BASE, *(a["cls"] for a in ARMS.values())}}
    if len(set(keys.values())) != 1 or (BASE != "NNMT2_LR_RI_TBE" and keys[BASE] == _key_of("NNMT2_LR_RI_TBE")):
        raise SystemExit(f"REFUSED: model keys: {keys}")
    print(json.dumps({"built": [ST["tag"], *ARMS], "keys": keys, "thresholds": len(picks)}))
    return 0


def _ev(t: pd.DataFrame, cache: dict, cap: float | None = None) -> np.ndarray:
    import importlib

    from research.nnmt2.mt2tev import _ev as ev

    spec = getattr(importlib.import_module(BASE), BASE).SIGNAL_TBATR
    return ev(t, cache, spec if cap is None else {**spec, "cap": cap})


def _frame_start(pair: str, start) -> pd.Timestamp:
    """First candle freqtrade loads for `pair` from `start` (as backtesting does: no fill before the data resumes)."""
    from freqtrade.configuration import TimeRange
    from freqtrade.data import history
    from research.indicator_screen import harvest as H

    d = history.load_pair_history(pair=pair, timeframe="15m", datadir=H.base_config()["datadir"],
                                  timerange=TimeRange("date", None, int(start.timestamp()), 0))
    return d["date"].min()


def _spike(t: pd.DataFrame, cache: dict, start=None, tol: float = 0.0) -> np.ndarray:
    """mt2wfix's spike veto per row (pair, date), on the cache from `start` (the backtest frame's first candle)."""
    from NNMT2_LR_RI_TBE_EV import TrainingSignals as TS
    from research.nnmt2.mt2tx import _ohlc

    sp, out = ST["spike"], pd.Series(False, index=t.index)
    for pair, g in t.groupby("pair", sort=False):
        c = cache.setdefault(pair, _ohlc(pair))
        if start is not None:  # the backtest frame starts at the first real candle >= start; the cache gap-fills
            c = c[c["date"] >= _frame_start(pair, start)]  # delistings (XRP 2021-01..2023-07) with flat bars
        c = c.reset_index(drop=True)
        r = pd.Series(TS._atr(c) / np.maximum(c["close"].to_numpy(float), 1e-12))
        ref = r.rolling(sp["window"], min_periods=sp["window"]).quantile(sp["q"]).shift(1)
        v = pd.DataFrame({"date": c["date"], "veto": (r > ref * (1 + tol)).to_numpy()})
        out.loc[g.index] = g[["date"]].merge(v, on="date", how="left")["veto"].fillna(False).to_numpy(bool)
    return out.to_numpy(bool)


def pick(fid: str) -> dict:
    from research.head_sizer import signals as HSS
    from research.indicator_screen import harvest as H
    from research.nnmt2.pick_mt2t import tail_rows

    HSS._no_transition()
    pairs = sorted(H.base_config()["exchange"]["pair_whitelist"])
    fold, ts = HSS.tails(fid, pairs)
    t = HSS.two_pass(f"{TABLE}_{fid}", "NNMT", fold, fold.train_start)
    diff = HSS._check(t, pd.read_parquet(HSS.SIG / f"{TABLE}_{fid}.parquet"), ["p_hit_hit", "p_signal_up"], TABLE)
    tail = tail_rows(t, ts, fold).reset_index(drop=True)
    tail["date"] = pd.to_datetime(tail["date"], utc=True)
    score = tail["p_hit_hit"].to_numpy(float) * tail["p_signal_up"].to_numpy(float)
    ev = _ev(tail, {})
    ok = np.isfinite(score) & np.isfinite(ev)
    score, ev = score[ok], ev[ok]
    rate = float(json.loads((STRAT / "research" / "nnmt2" / "mt2t" / "picks.json").read_text())[fid]["target_rate"])
    thr, ethr = round(float(np.quantile(score, 1.0 - rate)), 4), round(float(np.quantile(ev, 1.0 - rate)), 6)
    fix = {}
    if "cap" in ST:  # rate-matched thresholds for the fix arms, on the same tail rows
        cap = _ev(tail, {}, ST["cap"])[ok]
        fix["evcap_threshold"] = round(float(np.quantile(cap, 1.0 - rate)), 6)
        fix["evcap_achieved_rate"] = round(float(np.mean(cap >= fix["evcap_threshold"])), 5)
    if "spike" in ST:
        keep = ~_spike(tail, {})[ok]
        q = min(1.0, rate / max(float(keep.mean()), 1e-9))
        fix["evspk_threshold"] = round(float(np.quantile(ev[keep], 1.0 - q)), 6)
        fix["evspk_achieved_rate"] = round(float(np.mean(keep & (ev >= fix["evspk_threshold"]))), 5)
        fix["spike_veto_share"] = round(float(1.0 - keep.mean()), 5)
    return {"fold": fid, **fix, f"{ST['tag']}_test_max_diff": diff, "target_rate": rate, "tail_rows": int(len(ev)),
            "threshold": thr, "achieved_rate": round(float(np.mean(score >= thr)), 5),
            "ev_threshold": ethr, "ev_achieved_rate": round(float(np.mean(ev >= ethr)), 5),
            "share_ev_positive": round(float(np.mean(ev > 0)), 5),
            "hit_share": round(float(np.mean(tail["p_hit_hit"].to_numpy(float)[ok] >= 0.5)), 5)}


def check() -> int:
    from freqtrade.data.btanalysis import load_backtest_data
    from pick_threshold import _load_fold_context
    from research.nnmt2.mt2tev import OWN_EXITS
    from research.nnmt2.mt2tx import OTHER_EXITS, REPLAY_MIN_AGREE, replay

    res, ok, cache = {}, True, {}
    for arm, a in ARMS.items():
        plan, agree, nb = _plan(arm), 0, 0
        for f in plan["folds"]:
            fid = f["fold_id"]
            strat, _ = _load_fold_context(f["strategy_class"], plan["family"], plan["config"])
            strat.ft_load_hyper_params(False)
            et, want = float(strat.prediction_threshold.value), float(plan["thresholds"][fid])
            rec = json.loads((STRAT / "regime" / "arms" / f"{f['arm_tag']}_{fid.upper()}.json").read_text())
            t = load_backtest_data(USER / "backtest_results" / rec["result_file"], rec["strategy"])
            t = t.assign(date=pd.to_datetime(t["open_date"], utc=True) - pd.Timedelta("15min"),
                         close_date=pd.to_datetime(t["close_date"], utc=True))
            s = pd.read_parquet(SIG / f"{TABLE}_{fid}.parquet", columns=["pair", "date", "p_hit_hit", "p_signal_up"])
            s["date"] = pd.to_datetime(s["date"], utc=True)
            m = t[["pair", "date"]].merge(s, on=["pair", "date"], how="left")
            sc = (_ev(m, cache, ST["cap"] if a["score"] == "evcap" else None) if a["score"] != "p"
                  else (m["p_hit_hit"] * m["p_signal_up"]).to_numpy(float))
            spiked = 0
            if a["score"] == "evspk":  # no entry on a vetoed bar (the frame starts startup_candle_count bars early)
                start = pd.Timestamp(f["test_start"], tz="UTC") - pd.Timedelta(minutes=15 * strat.startup_candle_count)
                spiked = int(_spike(m, cache, start, SPIKE_TOL).sum())
            reasons = t["exit_reason"].value_counts().to_dict()
            bad = {k: v for k, v in reasons.items()
                   if not ((str(k).startswith("barrier_") or k in OTHER_EXITS) if a["barrier"] else k in OWN_EXITS)}
            b = t[t["exit_reason"].astype(str).str.startswith("barrier_")]
            e = replay(b, strat.SIGNAL_TBATR, cache)
            same = (e["exp_reason"] == b["exit_reason"]) & (e["exp_close"] == b["close_date"])
            agree, nb = agree + int(same.sum()), nb + len(b)
            r = {"n_trades": len(t), "threshold": want, "runtime_threshold": et,
                 "threshold_loaded_ok": round(et, 6) == round(want, 6), "barrier_floor": strat.SIGNAL_TBATR.get("floor"),
                 "no_score": int(np.isnan(sc).sum()),
                 "entry_violations": int((sc < want - SCORE_TOL[a["score"]]).sum()) + spiked, "spike_entries": spiked,
                 "exit_reasons": reasons, "unexpected_exit_reasons": bad,
                 "replay_agree": int(same.sum()), "replay_n": len(b)}
            r["pass"] = bool(r["threshold_loaded_ok"] and r["n_trades"] > 0 and not r["no_score"]
                             and not r["entry_violations"] and not bad and r["barrier_floor"] == ST["floor"])
            ok &= r["pass"]
            res[f"{arm}:{fid}"] = r
            print(arm, fid, json.dumps(r, default=str), flush=True)
        share = agree / max(nb, 1) if a["barrier"] else 1.0
        res[f"{arm}:replay"] = {"agree": agree, "n": nb, "share": round(share, 5), "pass": share >= REPLAY_MIN_AGREE}
        ok &= share >= REPLAY_MIN_AGREE
        print(arm, "replay", res[f"{arm}:replay"], flush=True)
    res["pass"] = bool(ok)
    (HERE / "check.json").write_text(json.dumps(res, indent=1, default=str))
    print("instrument pass:", res["pass"])
    return 0 if res["pass"] else 1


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
    out, rules = {"label": pr["label"]}, {}
    for rule in RULES:
        bar = judge_one(pr, *rule)
        d = bar["verdict"]
        if d == "PASS" and min(bar["early_gain_pp"], bar["late_gain_pp"]) < pr["small_margin_pp"]:
            d = "INCONCLUSIVE"
        k = " vs ".join(rule)
        rules[k] = bar
        out[f"decision {rule[0]}" if len(RULES) > 1 else "decision"] = "PASS (PROVISIONAL)" if d == "PASS" else d
        out[k] = bar
    out["descriptive"] = {f"{a} vs {c}": judge_one(pr, a, c) for a, c in DESCRIPTIVE}
    (HERE / "verdicts.json").write_text(json.dumps(out, indent=1, default=str))
    for k, r in [*rules.items(), *out["descriptive"].items()]:
        print(f"{k}: {r['verdict']} arm {r['arm_pp']:.2f} ctl {r['ctl_pp']:.2f} early {r['early_gain_pp']:+.2f} "
              f"late {r['late_gain_pp']:+.2f} paired {r['paired']['verdict']} p {r['paired']['p']} "
              f"trades {r['arm_trades']}/{r['ctl_trades']}")
    print({k: v for k, v in out.items() if k.startswith("decision")})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "pick", "check", "judge"])
    ap.add_argument("folds", nargs="*")
    ap.add_argument("--study", default="mt2f", choices=list(STUDIES))
    a = ap.parse_args(argv)
    _use(a.study)
    if a.cmd == "pick":
        HERE.mkdir(parents=True, exist_ok=True)
        rec = json.loads((HERE / "picks.json").read_text()) if (HERE / "picks.json").is_file() else {}
        for fid in a.folds:
            rec[fid] = pick(fid)
            print(json.dumps(rec[fid]), flush=True)
            (HERE / "picks.json").write_text(json.dumps(rec, indent=1))  # per fold
        return build()
    return {"build": build, "check": check, "judge": judge}[a.cmd]()


if __name__ == "__main__":
    raise SystemExit(main())
