"""087 maker exits with a shorter rest (research/kraken_mx/preregistration_rest.json): MX with MX_REST_MIN 2 (R2) or 5 (R5).

  books  MXR{n}1m_s{s} (f00-f14), MXR{n}y22m_s{s} (2022), MXR{n}_f15m_s{s} (f15); comparators = the 086 MX books

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.kraken_mx.rest build|keys|smoke|check|verdict
"""
from __future__ import annotations

import contextlib
import copy
import json
import sys

import numpy as np
import pandas as pd

from research.kraken_mx import mx

ARMS = {"R2": 2, "R5": 5}
OUT = mx.HERE / "out_rest"
SMOKE = "kn_mxr2smoke"
G = ("CLS", "PARENT", "RID", "BOOK", "REF", "OUT")
MX0 = {k: copy.copy(getattr(mx, k)) for k in G}           # the 086 MX settings


def _arm(a: str) -> dict:
    n = ARMS[a]
    return {"CLS": {p: f"{c}R{n}" for p, c in MX0["CLS"].items()}, "PARENT": dict(MX0["CLS"]),
            "RID": {"wf": lambda s, n=n: f"kn_he2s25mxr{n}_1m{'' if s == 1 else '_2'}",
                    "y22": lambda s, n=n: f"y22m_he2s25mxr{n}_{s}", "f15": lambda s, n=n: f"f15m_he2s25mxr{n}_{s}"},
            "BOOK": {"wf": f"MXR{n}1m_s{{s}}", "y22": f"MXR{n}y22m_s{{s}}", "f15": f"MXR{n}_f15m_s{{s}}"},
            "REF": dict(MX0["BOOK"]), "OUT": OUT / a}


for _a in ARMS:
    _g = _arm(_a)
    mx.mk.BOOKS.update({_g["BOOK"][p].format(s=s): (_g["RID"][p](s), s) for p in _g["BOOK"] for s in mx.SEEDS})


@contextlib.contextmanager
def use(a: str | None):
    """point mx's module settings at arm a (None = the 086 MX settings), restore afterwards"""
    g = MX0 if a is None else _arm(a)
    old = {k: getattr(mx, k) for k in G}
    for k in G:
        setattr(mx, k, g[k])
    try:
        yield g
    finally:
        for k, v in old.items():
            setattr(mx, k, v)


def _class(name: str, parent: str, n: int) -> None:
    (mx.NNNC / f"{name}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{name}: 087 maker exits with a {n}-minute rest on {parent} (research/kraken_mx/rest.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        f"from {parent} import {parent}  # noqa: E402\n\n\n"
        f"class {name}({parent}):\n    MX_REST_MIN = {n}\n")
    d = json.loads((mx.NNNC / f"{parent}.json").read_text())
    d["strategy_name"] = name
    (mx.NNNC / f"{name}.json").write_text(json.dumps(d, indent=4) + "\n")


def build() -> int:
    for a, n in ARMS.items():
        g = _arm(a)
        for p in g["CLS"]:
            _class(g["CLS"][p], g["PARENT"][p], n)
        for s in mx.SEEDS:
            src = MX0["RID"]["wf"](s)
            q, r = copy.deepcopy(mx.GC._plan(src)), g["RID"]["wf"](s)
            q.update(run_id=r, base_strategy=g["CLS"]["wf"], derived_from=src,
                     note=f"087 maker exits, {n}-minute rest, on HE2 + S25 f00-f14 at 1-minute detail, seed {s}")
            for f in q["folds"]:
                f.update(strategy_class=f"{g['CLS']['wf']}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
            mx.GC._write(r, q)
            src = MX0["RID"]["y22"](s)
            q, r = copy.deepcopy(mx.Y._plan(src)), g["RID"]["y22"](s)
            q.update(run_id=r, base_strategy=g["CLS"]["y22"], derived_from=src,
                     note=f"087 maker exits, {n}-minute rest, on HE2 + S25 in 2022 at 1-minute detail, seed {s}")
            for f in q["folds"]:
                f.update(strategy_class=f"{g['CLS']['y22']}_{f['fold_id']}",
                         model_dir=f"user_data/strategies/saved_data/{g['CLS']['y22']}_{f['fold_id']}",
                         arm_tag=f"{r}_{f['fold_id']}", status="planned")
            for k in ("validated", "validation_errors", "stress_test_note"):
                q.pop(k, None)
            mx.Y._write(r, q)
            src = MX0["RID"]["f15"](s)
            mx.F._derive(g["RID"]["f15"](s), src, g["CLS"]["f15"], mx.CFG["f15"],
                         f"087 maker exits, {n}-minute rest, on HE2 + S25 on f15 at 1-minute detail, seed {s}",
                         mx.F._plan(src)["thresholds"]["f15"])
    g = _arm("R2")
    q = copy.deepcopy(mx.GC._plan(g["RID"]["wf"](1)))
    q.update(run_id=SMOKE, note="087 smoke run (R2 mechanics only; P&L not read)")
    q["folds"] = [dict(f, arm_tag=f"{SMOKE}_{f['fold_id']}") for f in q["folds"] if f["fold_id"] == "f14"]
    mx.GC._write(SMOKE, q)
    print("built")
    return 0


def keys() -> int:
    rc = 0
    for a in ARMS:
        with use(a):
            rc |= mx.keys()
    return rc


def _same_price(es: list, e: dict) -> bool:
    """amendment 1: a fill at the fallback minute whose fallback asked for the post's own price (freqtrade kept the order)"""
    return any(f["event"] == "fallback" and f["post_time"] == e["order_time"] and f["at"] == e["at"]
               and abs(f["new"] - f["price"]) < 1e-12 and abs(e["price"] - f["price"]) < 1e-12 for f in es)


def _late(e: dict, n: int) -> bool:
    return pd.Timestamp(e["at"]) - pd.Timestamp(e["order_time"]) > pd.Timedelta(minutes=n - 1)


def _rest(ev: dict, n: int) -> dict:
    """fallbacks exactly n minutes after their post; maker fills at most n - 1 minutes after, except the amendment-1 case"""
    fb_bad = fill_bad = same = 0
    for es in ev.values():
        for e in es:
            if e["event"] == "fallback":
                fb_bad += int(pd.Timestamp(e["at"]) - pd.Timestamp(e["post_time"]) != pd.Timedelta(minutes=n))
            elif e["event"] == "fill" and _late(e, n):
                ok = _same_price(es, e)
                same += int(ok)
                fill_bad += int(not ok)
    return {"fallbacks_off_rest": fb_bad, "fills_after_rest": fill_bad, "same_price_fallback_fills": same}


def _xm(t: pd.DataFrame, ev: dict, n: int) -> pd.Series:
    """maker exit = a post filled within the rest; amendment 1: a same-price fill at the fallback minute is taker"""
    return pd.Series([any(e["event"] == "fill" and not (_late(e, n) and _same_price(es, e)) for e in es)
                      for es in (ev.get((p, o.isoformat()), []) for p, o in zip(t.pair, t.open_date))], index=t.index)


def check() -> int:
    ok_all = True
    for a, n in ARMS.items():
        with use(a) as g:
            rc = mx.check()
            out = json.loads((g["OUT"] / "instrument.json").read_text())
            for p in g["BOOK"]:
                for s in mx.SEEDS:
                    b = g["BOOK"][p].format(s=s)
                    r = _rest(mx._events(b), n)
                    out["books"][b].update(r)
                    if r["fallbacks_off_rest"] or r["fills_after_rest"]:
                        out["books"][b]["pass"] = False
                        rc = 1
                    print(b, r)
            out["pass"] = all(v["pass"] for v in out["books"].values())
            (g["OUT"] / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
            ok_all &= rc == 0 and out["pass"]
    print("instrument (both arms)", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


def smoke() -> int:
    """R2 mechanics on seed 1, f14: sidecar checks only; P&L not read"""
    with use("R2") as g:
        mx.mk.BOOKS["MXR2smoke"] = (SMOKE, 1)
        t, ev = mx.M1.trades("MXR2smoke"), mx._events(g["BOOK"]["wf"].format(s=1))
        t = t[t.fold_id == "f14"]
        r = {"trades": int(len(t)), "folds_bad_log": mx._log_bad("MXR2smoke", "wf", mx._key_for("wf", 1)), **mx._mech(t, ev),
             **_rest(ev, 2), "events": pd.Series([e["event"] for v in ev.values() for e in v]).value_counts().to_dict()}
        print(json.dumps(r))
        OUT.mkdir(exist_ok=True)
        (OUT / "smoke.json").write_text(json.dumps(r, indent=1) + "\n")
    return 0


def _book(a: str | None, p: str, s: int, recorded: bool = False) -> tuple:
    with use(a) as g:
        b = g["BOOK"][p].format(s=s)
        t, ev = mx.M1.trades(b), mx._events(b)
        xm = mx._xm(t, ev) if recorded else _xm(t, ev, ARMS.get(a, 15))
        return mx.net(t, xm), t, ev


def verdict() -> int:
    for a in ARMS:
        if not json.loads((OUT / a / "instrument.json").read_text())["pass"]:
            print(f"REFUSED: instrument failed for {a} -- INCONCLUSIVE, no P&L read")
            return 1
    from research.cash_hurdle.cash import add_floor

    bound = json.loads((mx.OUT / "bound.json").read_text())["seed_mean_bound_pts"]
    he = json.loads((mx.OUT / "verdict.json").read_text())["seed_mean"]["HE2+S25"]
    f = {"wf": mx._pct, "y22": mx._y22, "f15": mx._f15}
    ref = {s: {p: f[p](_book(None, p, s)[0]) for p in f} for s in mx.SEEDS}
    rec = {s: mx._pct(_book(None, "wf", s, recorded=True)[0]) for s in mx.SEEDS}
    res = {"basis": "as 086: 1-minute detail; f00-f14 %/yr at a fixed 10k wallet; 2022 quarters on a fresh 10k wallet summed, "
                    "drawdown chained; f15 total over 90 days. Amendment 1: a same-price fill at the fallback minute is a taker "
                    "exit, for the arms and for MX", "MX": ref, "MX_wf_as_recorded_086": rec, "arms": {}}
    for a in ARMS:
        r = {"seeds": {}}
        for s in mx.SEEDS:
            row = {}
            for p in f:
                w, t, ev = _book(a, p, s)
                row[p] = {"arm": f[p](w), "MX": ref[s][p], "trades": int(len(t))}
                if p == "wf":
                    row[p]["diag"] = mx._diag(t, ev)
            row["gain_vs_MX"] = {e: round(row["wf"]["arm"][e] - row["wf"]["MX"][e], 2) for e in mx.HO.H}
            row["beats_MX_both_halves"] = all(v > 0 for v in row["gain_vs_MX"].values())
            row["risk_met_2022"] = row["y22"]["arm"]["risk_met"]
            r["seeds"][str(s)] = row
        mean = {e: round(float(np.mean([r["seeds"][str(s)]["wf"]["arm"][e] for s in mx.SEEDS])), 2) for e in mx.HO.H}
        mref = {e: round(float(np.mean([ref[s]["wf"][e] for s in mx.SEEDS])), 2) for e in mx.HO.H}
        g = {e: round(mean[e] - mref[e], 2) for e in mx.HO.H}
        r.update(seed_mean=mean, seed_mean_MX=mref, gain_vs_MX=g, gain_vs_HE2S25={e: round(mean[e] - he[e], 2) for e in mx.HO.H},
                 bound_share={e: round(g[e] / bound[e], 2) for e in mx.HO.H}, cash_floor=add_floor(mean),
                 worthwhile=all(v > 10 for v in mean.values()),
                 tier="KEPT" if all(r["seeds"][str(s)]["beats_MX_both_halves"] and r["seeds"][str(s)]["risk_met_2022"]
                                    for s in mx.SEEDS) else "DROPPED")
        res["arms"][a] = r
    kept = [a for a in ARMS if res["arms"][a]["tier"] == "KEPT"]
    res["candidate"] = (f"HE2+S25+MX{max(kept, key=lambda a: sum(res['arms'][a]['seed_mean'].values()))}" if kept
                        else "HE2+S25+MX (rest 15)")
    OUT.mkdir(exist_ok=True)
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1) + "\n")
    for a in ARMS:
        r = res["arms"][a]
        print(a, r["tier"], "mean", r["seed_mean"], "vs MX", r["seed_mean_MX"], "gain", r["gain_vs_MX"], "bound share", r["bound_share"])
        for s in mx.SEEDS:
            x = r["seeds"][str(s)]
            print("  seed", s, "gain", x["gain_vs_MX"], "2022", x["y22"]["arm"]["y2022"], x["y22"]["arm"]["chained_dd"],
                  "f15", x["f15"]["arm"]["total_pct"], "vs MX", x["f15"]["MX"]["total_pct"])
    print("candidate", res["candidate"])
    return 0


if __name__ == "__main__":
    raise SystemExit({"build": build, "keys": keys, "smoke": smoke, "check": check, "verdict": verdict}[sys.argv[1]]())
