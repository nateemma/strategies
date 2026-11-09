"""043 T025/T031: instrument checks -> break-even B(era, model) -> achievable A -> verdict, exactly as
preregistration.json states. Refuses unless the rule was committed before every result it reads.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.leak_oracle.verdict
"""
from __future__ import annotations

import json
import sys

import numpy as np

from research.leak_oracle import common as C

CELLS = C.RESULTS / "cells.json"
ACHIEVABLE = C.RESULTS / "achievable.json"
OUT = C.RESULTS / "verdict.json"
NET = "net5"


def ladder(pr: dict, model: str) -> list[tuple[str, float]]:
    """(tag prefix, nominal BA), ascending. BA 0.50 is flip p=0.50 for both models."""
    g = pr["grid"]
    if model == "flip":
        lv = [(f"flip_p{round(p * 100):02d}", round(1 - p, 2)) for p in sorted(g["flip_p"], reverse=True)]
    else:
        lv = [("flip_p50", 0.50)] + [(f"mag_b{round(b * 100):02d}", b) for b in sorted(g["magnitude_nominal_BA"])]
    return lv + [("perfect", 1.0)]


def seeds_of(cells: dict, prefix: str) -> list[str]:
    return [prefix] if prefix in cells else sorted(t for t in cells if t.startswith(prefix + "_s"))


def level_stats(cells: dict, prefix: str, era: str) -> dict:
    off = cells["off"]["eras"][era]
    tags = seeds_of(cells, prefix)
    rows = [cells[t]["eras"][era] for t in tags]
    nets = np.array([r.get(NET, 0.0) for r in rows], float)
    diffs = nets - off.get(NET, 0.0)
    bas = [r.get("skill", {}).get("BA") for r in rows]
    bas = np.array([b for b in bas if b is not None], float)
    n = len(rows)
    se = float(nets.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {"prefix": prefix, "n_seeds": n, "zero_trade": any(r["n_trades"] == 0 for r in rows) or off["n_trades"] == 0,
            "BA": round(float(bas.mean()), 4) if len(bas) else None,
            "net_mean": round(float(nets.mean()), 3), "net_se": round(se, 3),
            "diff_mean": round(float(diffs.mean()), 3), "n_pos_diff": int((diffs > 0).sum()),
            "n_pos_net": int((nets > 0).sum()),
            "trades_mean": round(float(np.mean([r["n_trades"] for r in rows])), 1)}


def passes(st: dict) -> bool:
    if st["n_seeds"] == 1:
        return st["diff_mean"] > 0 and st["net_mean"] > 0
    need = 4 if st["n_seeds"] == 5 else int(np.ceil(0.8 * st["n_seeds"]))
    return (st["diff_mean"] > 0 and st["n_pos_diff"] >= need and st["net_mean"] > 0 and st["n_pos_net"] >= need)


def break_even(cells: dict, era: str, model: str, pr: dict) -> dict:
    stats = [level_stats(cells, p, era) for p, _ in ladder(pr, model)]
    for s, (_, nom) in zip(stats, ladder(pr, model)):
        s["nominal"] = nom
        s["passes"] = passes(s)
    zero = any(s["zero_trade"] for s in stats)
    B = None
    if stats[-1]["passes"]:
        i = len(stats) - 1
        while i > 0 and stats[i - 1]["passes"]:
            i -= 1
        B = stats[i]["BA"]
    return {"B": B, "none": B is None, "zero_trade": zero, "levels": stats}


AMEND1 = C.HERE / "preregistration_amend1.json"
AMEND2 = C.HERE / "preregistration_amend2_data.json"


def per_trade_diff_ci(era: str, seed: int = 1, B: int = 2000) -> tuple[float, float, float]:
    """preregistration_amend1: day-block bootstrap of mean net/trade (flip-0.5 pooled) - (off)."""
    from research.leak_oracle.cells import trades

    def net(tag):
        t, _ = trades(tag)
        t = t[t["era"] == era]
        x = (t["profit_abs"] - t["stake_amount"] * 2 * C.VERDICT_BPS / 1e4).to_numpy(float)
        return x, t["close_date"].dt.floor("D").to_numpy()

    rng = np.random.default_rng(seed)

    def boot(x, d):
        days = np.unique(d)
        idx = {k: np.where(d == k)[0] for k in days}
        out = np.empty(B)
        for b in range(B):
            out[b] = x[np.concatenate([idx[k] for k in rng.choice(days, len(days))])].mean()
        return out

    o, od = net("off")
    fl = [net(t) for t in sorted(t for t in _CELLS_TAGS if t.startswith("flip_p50_s"))]
    f, fd = np.concatenate([x for x, _ in fl]), np.concatenate([d for _, d in fl])
    diff = boot(f, fd) - boot(o, od)
    return float(f.mean() - o.mean()), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


_CELLS_TAGS: list[str] = []


def instrument_checks(cells: dict, pr: dict) -> dict:
    _CELLS_TAGS[:] = list(cells)
    out = {"ok": True, "eras": {}}
    for era in C.ERAS:
        off, perf = cells["off"]["eras"][era], cells["perfect"]["eras"][era]
        f50 = [cells[t]["eras"][era] for t in seeds_of(cells, "flip_p50")]
        ba50 = [r["skill"]["BA"] for r in f50]
        ptn = np.array([r.get(f"{NET}_per_trade", np.nan) for r in f50], float)
        se = float(np.nanstd(ptn, ddof=1) / np.sqrt(len(ptn)))
        off_pt = off.get(f"{NET}_per_trade", np.nan)
        e = {"perfect_BA": perf["skill"]["BA"], "perfect_BA_is_1": perf["skill"]["BA"] == 1.0,
             "perfect_differs_from_off": (perf["n_trades"], perf.get("gross")) != (off["n_trades"], off.get("gross")),
             "flip50_BA": ba50, "flip50_BA_ok": all(abs(b - 0.5) <= 0.02 for b in ba50),
             "flip50_per_trade_net_mean": round(float(np.nanmean(ptn)), 5), "flip50_per_trade_se": round(se, 5),
             "off_per_trade_net": off_pt,
             "flip50_per_trade_ok_ORIGINAL": abs(float(np.nanmean(ptn)) - off_pt) <= 2 * se}
        d, lo, hi = per_trade_diff_ci(era)
        e["flip50_per_trade_diff"] = round(d, 4)
        e["flip50_per_trade_diff_ci95"] = [round(lo, 4), round(hi, 4)]
        e["flip50_per_trade_ok"] = lo <= 0.0 <= hi  # preregistration_amend1 (the original check was mis-specified)
        e["ok"] = e["perfect_BA_is_1"] and e["perfect_differs_from_off"] and e["flip50_BA_ok"] and e["flip50_per_trade_ok"]
        out["eras"][era] = e
        out["ok"] &= e["ok"]
    return out


def replay_check(cells: dict, be_mag: dict, era: str) -> dict | None:
    rp = cells.get("replay_logistic", {}).get("eras", {}).get(era)
    if not rp or not rp.get("skill") or rp["skill"].get("BA") is None:
        return None
    pts = sorted((s["BA"], s["net_mean"], s["net_se"]) for s in be_mag["levels"] if s["BA"] is not None)
    x, y, se = (np.array(v) for v in zip(*pts))
    ba = rp["skill"]["BA"]
    pred, pse = float(np.interp(ba, x, y)), float(np.interp(ba, x, se))
    return {"BA": ba, "net": rp.get(NET), "n_trades": rp["n_trades"], "curve_net_at_BA": round(pred, 3),
            "curve_se_at_BA": round(pse, 3), "flag": abs(rp.get(NET, 0.0) - pred) > 2 * max(pse, 1e-9)}


def decide(per_era: dict, achievable: dict, pr: dict) -> str:
    B = {e: per_era[e]["magnitude"]["B"] for e in C.ERAS}
    if any(per_era[e]["magnitude"]["none"] for e in C.ERAS):
        return "DONT_BUILD"
    if any(per_era[e]["magnitude"]["zero_trade"] for e in C.ERAS):
        return "INCONCLUSIVE"
    if any(achievable[p][e]["n_candidates"] < pr["minimum_candidates_per_era"]
           for p in achievable for e in C.ERAS):
        return "INCONCLUSIVE"
    preds = [p for p in achievable if p != "null"]
    if any(all(achievable[p][e]["BA"] >= B[e] for e in C.ERAS) for p in preds):
        return "BUILD"
    if all(any(achievable[p][e]["ci95"][1] < B[e] for e in C.ERAS) for p in preds):
        return "DONT_BUILD"
    return "INCONCLUSIVE"


def main(argv=None) -> int:
    rc = C.refuse_unless_registered([CELLS, ACHIEVABLE]) or C.refuse_unless_registered([CELLS, ACHIEVABLE], prereg=AMEND1)
    if not rc and AMEND2.exists():  # data amendment: results must post-date the 1 h backfill
        rc = C.refuse_unless_registered([CELLS, ACHIEVABLE], prereg=AMEND2)
    if not rc and C.VARIANT_PREREG is not None:
        rc = C.refuse_unless_registered([CELLS, ACHIEVABLE], prereg=C.VARIANT_PREREG)
    if rc:
        return rc
    pr = C.prereg()
    cells = json.loads(CELLS.read_text())
    ach_doc = json.loads(ACHIEVABLE.read_text())
    gaps = {t: c["missing_windows"] for t, c in cells.items() if c.get("missing_windows")}
    if gaps:  # a failed backtest (e.g. exchange unreachable) must not be read as a cell
        print(f"REFUSED: {len(gaps)} arms have missing windows: {dict(list(gaps.items())[:5])}")
        return 5
    if ach_doc.get("null_failed"):
        print("REFUSED: the achievable-skill null control failed; no achievable result may be read")
        return 2
    checks = instrument_checks(cells, pr)
    print("INSTRUMENT CHECKS (read before any mid-level result):", "OK" if checks["ok"] else "FAILED")
    print(json.dumps(checks, indent=1))
    if not checks["ok"]:
        C.write_json(OUT, {"verdict": "INSTRUMENT_FAILED", "instrument_checks": checks})
        return 1
    ach = ach_doc["predictors"]
    per_era = {}
    for era in C.ERAS:
        mag = break_even(cells, era, "magnitude", pr)
        flp = break_even(cells, era, "flip", pr)
        best = max((p for p in ach if p != "null"), key=lambda p: ach[p][era]["BA"])
        per_era[era] = {"magnitude": mag, "flip": flp, "B_magnitude": mag["B"], "B_flip": flp["B"],
                        "A_best": ach[best][era]["BA"], "best_predictor": best,
                        "gap": None if mag["B"] is None else round(mag["B"] - ach[best][era]["BA"], 4),
                        "replay": replay_check(cells, mag, era)}
    v = decide(per_era, ach, pr)
    doc = {"verdict": v, "variant": C.VARIANT or "base", "rule_commit": C._git("log", "-1", "--format=%H", "--", str(C.PREREG.relative_to(C.STRAT))),
           "instrument_checks": checks, "per_era": per_era}
    C.write_json(OUT, doc)
    print(f"VERDICT: {v}")
    for era in C.ERAS:
        e = per_era[era]
        print(f"  {era:5s} B_mag={e['B_magnitude']} B_flip={e['B_flip']} A_best={e['A_best']} "
              f"({e['best_predictor']}) gap={e['gap']} replay={e['replay']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
