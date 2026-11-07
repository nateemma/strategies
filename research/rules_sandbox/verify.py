"""Sandbox vs freqtrade on existing walk-forward records (feature 042, FR-017 to FR-020, FR-030, contract C7).

The tolerances are frozen in verification_preregistration.json before any comparison; this refuses if that file is
uncommitted or changed. A miss is explained, sized and stays a miss until a replay fix brings it within the unchanged
tolerances: an explained divergence does not pass.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.rules_sandbox.verify [--row 0]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from evaluation import bootstrap, pool as POOL  # noqa: F401  (pool pins bootstrap.BT_RESULTS)
from research.rules_sandbox import books as B
from research.rules_sandbox.manifest import STRAT

HERE = Path(__file__).resolve().parent
PREREG = HERE / "verification_preregistration.json"
OUT_J, OUT_M = HERE / "verification.json", HERE / "verification.md"
FIXES = HERE / "replay_fixes.json"
ARMS = STRAT / "regime" / "arms"


class Refused(ValueError):
    pass


def frozen_check(path: Path = PREREG) -> None:
    rel = path.relative_to(STRAT)
    run = lambda *a: subprocess.check_output(["git", "-C", str(STRAT), *a], text=True).strip()  # noqa: E731
    if not run("log", "-1", "--format=%H", "--", str(rel)):
        raise Refused(f"{rel} is not committed: tolerances are frozen before any comparison")
    if run("status", "--porcelain", "--", str(rel)):
        raise Refused(f"{rel} has uncommitted changes: tolerances are never edited after the freeze")


def _key(pair, o, c) -> tuple:
    return (pair, pd.Timestamp(o).tz_convert("UTC") if pd.Timestamp(o).tzinfo else pd.Timestamp(o, tz="UTC"),
            pd.Timestamp(c).tz_convert("UTC") if pd.Timestamp(c).tzinfo else pd.Timestamp(c, tz="UTC"))


def real_fold(book: dict, fold: str) -> tuple:
    rec = json.loads((ARMS / f"{book['folds'][fold]['arm_tag']}_{fold.upper()}.json").read_text())
    rows = bootstrap._trades(rec) or []
    return rec, rows


def compare_book(name: str, folds: list | None = None) -> dict:
    """Replay a book on its own settings and compare it with its record, per fold."""
    book = B.load(name)
    out = {}
    for fold in folds or sorted(book["folds"]):
        res, live = B.replay_fold(book, fold)
        rec, rows = real_fold(book, fold)
        scale = bootstrap._scale(rec, rows) if rows else 0.01
        rk = {_key(r["pair"], r["open_date"], r["close_date"]): r for r in rows}
        sk = {_key(t.pair, t.open_date, t.close_date): t for t in res.trades}
        both = set(rk) & set(sk)
        open_s = {(k[0], k[1]): k for k in sk}
        open_r = {(k[0], k[1]): k for k in rk}
        causes: dict = {}

        def add(cause, pp):
            causes.setdefault(cause, {"n": 0, "pp": 0.0})
            causes[cause]["n"] += 1
            causes[cause]["pp"] += abs(pp)

        spans = {}
        for t in res.trades:
            spans.setdefault(t.pair, []).append(_key(t.pair, t.open_date, t.close_date)[1:])
        for k in set(rk) - both:
            pp = (rk[k]["profit_abs"] or 0.0) * scale
            if k[:2] in open_s:
                add("fills: same entry, different exit", pp)
            elif any(o <= k[1] < c for o, c in spans.get(k[0], [])):
                add("pair re-sequencing: the pair was held in the replay", pp)
            elif live.get("no_slot", 0) or live.get("no_stake", 0):
                add("wallet contention", pp)
            else:
                add("other: entry only in freqtrade", pp)
        for k in set(sk) - both:
            if k[:2] in open_r:
                continue  # counted above
            pp = sk[k].profit_abs * scale
            if any(_key(r["pair"], r["open_date"], r["close_date"])[1] <= k[1] < _key(r["pair"], r["open_date"], r["close_date"])[2]
                   for r in rows if r["pair"] == k[0]):
                add("pair re-sequencing: the pair was held in freqtrade", pp)
            elif live.get("no_slot", 0) or live.get("no_stake", 0):
                add("wallet contention", pp)
            else:
                add("other: entry only in the replay", pp)
        stake_pp = sum(abs((sk[k].stake - (rk[k].get("stake_amount") or 0.0)) * sk[k].profit_ratio * scale) for k in both)
        if stake_pp > 0.005:
            causes["fills: stake differs"] = {"n": sum(abs(sk[k].stake - (rk[k].get("stake_amount") or 0.0)) > 1.0 for k in both), "pp": stake_pp}
        out[fold] = {"recorded": len(rk), "replay": len(sk), "union": len(set(rk) | set(sk)), "matched": len(both),
                     "wallet_real": rec.get("wallet_profit_pct") or 0.0, "wallet_replay": res.wallet_profit_pct or 0.0,
                     "causes": causes}
    return out


def level(per_fold: dict, tol: dict) -> dict:
    union = sum(v["union"] for v in per_fold.values())
    matched = sum(v["matched"] for v in per_fold.values())
    share = matched / union if union else 1.0
    diffs = {f: v["wallet_replay"] - v["wallet_real"] for f, v in per_fold.items()}
    worst = max(abs(x) for x in diffs.values())
    return {"match": share, "match_ok": share >= tol["trade_match_min"], "wallet_diff_max": worst,
            "wallet_ok": worst <= tol["wallet_pp_max"], "wallet_diffs": diffs}


def gain_test(replay: float, real: float, tol: dict) -> dict:
    """FR-018: within the larger of gain_abs_pp or gain_rel x |real|; same sign when either side exceeds sign_above_pp."""
    limit = max(tol["gain_abs_pp"], tol["gain_rel"] * abs(real))
    err = abs(replay - real)
    sign_due = abs(replay) > tol["sign_above_pp"] or abs(real) > tol["sign_above_pp"]
    sign_ok = (not sign_due) or (replay * real > 0)
    return {"replay": replay, "real": real, "error": err, "limit": limit, "within": err <= limit, "sign_ok": sign_ok,
            "pass": err <= limit and sign_ok}


def row_result(row: dict, arm: dict, ctl: dict, tol: dict, early: list, late: list) -> dict:
    gains = {f: {"replay": arm[f]["wallet_replay"] - ctl[f]["wallet_replay"],
                 "real": arm[f]["wallet_real"] - ctl[f]["wallet_real"]} for f in arm if f in ctl}
    halves = {"all": list(gains)} if row.get("window") == "summed" else {"early": early, "late": late}
    tests = {h: gain_test(sum(gains[f]["replay"] for f in fs if f in gains), sum(gains[f]["real"] for f in fs if f in gains), tol)
             for h, fs in halves.items()}
    la, lc = level(arm, tol), level(ctl, tol)
    ok = la["match_ok"] and la["wallet_ok"] and lc["match_ok"] and lc["wallet_ok"] and all(t["pass"] for t in tests.values())
    return {**row, "pass": ok, "arm_level": la, "control_level": lc, "gain_tests": tests, "gains_per_fold": gains,
            "gain_error_pp": max(t["error"] for t in tests.values())}


def rate_classes(rows: list) -> dict:
    """FR-030: any row outside tolerance makes its class UNVERIFIED; the class's gain error is its largest half error."""
    out: dict = {}
    for r in rows:
        c = out.setdefault(r["class"], {"rating": "VERIFIED", "gain_error_pp": 0.0, "rows": 0, "misses": []})
        c["rows"] += 1
        c["gain_error_pp"] = max(c["gain_error_pp"], r["gain_error_pp"])
        if not r["pass"]:
            c["rating"] = "UNVERIFIED"
            c["misses"].append(f"{r['arm']} vs {r['control']}")
    return out


def causes_of(per_fold: dict) -> dict:
    out: dict = {}
    for v in per_fold.values():
        for c, x in v["causes"].items():
            o = out.setdefault(c, {"n": 0, "pp": 0.0})
            o["n"] += x["n"]
            o["pp"] += x["pp"]
    return {k: {"n": v["n"], "pp": round(v["pp"], 3)} for k, v in out.items()}


def render(rep: dict) -> str:
    L = ["# Sandbox verification (042)", "", "Sandbox vs freqtrade on existing records. **Screens only; never a verdict.**",
         "Tolerances frozen in `verification_preregistration.json`.", "", "## Ratings", "",
         "| Class | Rating | Gain error (pp) | Rows | Misses |", "|---|---|---:|---:|---|"]
    for c, v in sorted(rep["classes"].items()):
        L.append(f"| {c} | **{v['rating']}** | {v['gain_error_pp']:.2f} | {v['rows']} | {', '.join(v['misses']) or 'none'} |")
    L += ["", "## Rows", "", "| Class | Arm | Control | Seed | Match arm / ctl | Max wallet diff arm / ctl (pp) | Gain replay vs real (pp) | Pass |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        g = "; ".join(f"{h} {t['replay']:+.2f} vs {t['real']:+.2f}" for h, t in r["gain_tests"].items())
        L.append(f"| {r['class']} | {r['arm']} | {r['control']} | {r.get('seed', '')} | {r['arm_level']['match']:.3f} / {r['control_level']['match']:.3f} | "
                 f"{r['arm_level']['wallet_diff_max']:.2f} / {r['control_level']['wallet_diff_max']:.2f} | {g} | {'yes' if r['pass'] else '**no**'} |")
    L += ["", "## Divergences by book", "", "| Book | Cause | Trades | Size (pp, absolute) |", "|---|---|---:|---:|"]
    for b, cs in sorted(rep["causes"].items()):
        for c, v in sorted(cs.items(), key=lambda kv: -kv[1]["pp"]):
            L.append(f"| {b} | {c} | {v['n']} | {v['pp']:.2f} |")
    L += ["", "## Replay fixes", ""] + [f"- {x['date']}, `{x['where']}`: {x['cause']} Effect: {x['effect']}." for x in rep.get("fixes", [])]
    return "\n".join(L) + "\n"


def run(only=None, path: Path = PREREG) -> dict:
    frozen_check(path)
    pr = json.loads(path.read_text())
    tol = pr["tolerances"]
    done: dict = {}

    def book(name):
        if name not in done:
            done[name] = compare_book(name)
            print(name, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in level(done[name], tol).items() if k != "wallet_diffs"}), flush=True)
        return done[name]

    rows = []
    for i, row in enumerate(pr["rows"]):
        if only is not None and i != only:
            continue
        rows.append(row_result(row, book(row["arm"]), book(row["control"]), tol, pr["early"], pr["late"]))
    fixes = json.loads(FIXES.read_text()) if FIXES.is_file() else []
    rep = {"rows": rows, "classes": rate_classes(rows), "causes": {b: causes_of(v) for b, v in done.items()},
           "per_fold": done, "fixes": fixes}
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", type=int)
    a = ap.parse_args(argv)
    try:
        rep = run(a.row)
    except Refused as e:
        print("REFUSED:", e)
        return 2
    if a.row is None:
        OUT_J.write_text(json.dumps(rep, indent=1, default=str) + "\n")
        OUT_M.write_text(render(rep))
    print(render(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
